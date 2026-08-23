# src/main_model/train.py
#
# AUDIT NOTE -- changes vs. the uploaded train_temporal_cnn.py:
#
# 1. [CRITICAL] Checkpoint selection was based on validation ACCURACY
#    (optionally track-aggregated), computed via a full evaluation pass
#    every single epoch. You confirmed the baseline selects the checkpoint
#    by validation LOSS. Fixed: checkpointing now uses val_loss from the
#    lightweight validate() pass, exactly like the baseline. The expensive
#    full_evaluate() (classification report, confusion matrix, per-class
#    CSV, plots) now runs ONLY ONCE at the end, on the best checkpoint --
#    not every epoch. This also removes ~80x redundant disk writes to
#    val_debug/ that the uploaded version produced.
#
# 2. [CRITICAL] Experiment naming was derived from
#    `Path(__file__).resolve().parents[1].name` -- i.e. the name of the
#    parent folder this file lives in. Under your main_model workflow, where
#    this exact file always lives at src/main_model/train.py, that would
#    make EXPERIMENT_NAME collapse to the literal string "main_model" for
#    every single run, silently overwriting prior results directories.
#    Fixed: EXPERIMENT_NAME is now an explicit, required-or-defaulted CLI
#    argument, independent of file location, per section 11 of the project
#    spec ("Do NOT make the folder name the only source of experiment
#    identity").
#
# 3. Track aggregation is now applied strictly as a downstream step AFTER
#    the best checkpoint is selected and evaluated at the segment level --
#    it can no longer influence which checkpoint is kept. If --aggregate_tracks
#    is passed, an ADDITIONAL track-level evaluation is produced alongside
#    (not instead of) the segment-level one.
#
# 4. Added: explicit SEED (default 42), seeding python/numpy/torch RNGs,
#    with cudnn determinism settings and a documented tradeoff. Seed is
#    saved in config.json.
#
# 5. Added: full config.json matching the project's standardized schema
#    (section 13), including feature/channel names for the active mode.
#
# 6. Everything else -- AdamW, weighted CrossEntropyLoss, ReduceLROnPlateau,
#    early stopping patience, batch size, dropout, model architecture --
#    unchanged from the uploaded file.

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

from src.track_aggregation.model import build_model
from src.track_aggregation.evaluate import full_evaluate, evaluate_track_aggregated
from src.track_aggregation.temporal_dataset import (
    compute_class_weights,
    make_dataloaders,
    make_split_datasets,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────
TENSOR_DIR  = Path("data/processed/temporal_tensors")
RESULTS_DIR = Path("results")

# channel counts per mode (matches build_temporal_tensor_dataset.py exactly)
IN_CHANNELS = {
    "static":   13,
    "movement": 17,
    "hybrid":   30,   # 13 + 17
}
PHRASE_DIM = 321   # 144 + 27 + 150

# Channel/feature names for config.json + future feature-importance work.
# Mirrors the channel construction order in build_temporal_tensor_dataset.py.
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
    "static": STATIC_CHANNEL_NAMES,
    "movement": MOVEMENT_CHANNEL_NAMES,
    "hybrid": HYBRID_CHANNEL_NAMES,
    "phrase": PHRASE_FEATURE_NAMES,
}

# ── reproducibility ─────────────────────────────────────────────────────────

def set_seed(seed: int, deterministic_cuda: bool = True):
    """
    Seed all relevant RNGs. If deterministic_cuda is True, cudnn is set to
    deterministic mode (cudnn.deterministic=True, cudnn.benchmark=False).

    TRADEOFF: deterministic cudnn algorithms are typically slower than the
    auto-tuned benchmark mode, and full bit-for-bit reproducibility across
    different GPU models/driver versions is still not guaranteed even with
    this setting. This is a reasonable default for a research pipeline
    where comparability across runs matters more than raw training speed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ── training config ────────────────────────────────────────────────────────
DEFAULT_CFG = dict(
    batch_size    = 32,
    lr            = 1e-3,
    weight_decay  = 1e-4,
    max_epochs    = 80,
    patience      = 12,           # early stopping patience
    lr_patience   = 5,
    lr_factor     = 0.5,
    min_lr        = 1e-6,
    dropout       = 0.3,
    num_workers   = 2,
)


# ── training loop ──────────────────────────────────────────────────────────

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
    """Lightweight validation pass: returns (val_loss, val_accuracy).
    Used for checkpoint selection and LR scheduling -- NOT for the full
    classification report (that only runs once, at the end, on the best
    checkpoint -- see full_evaluate in evaluate.py)."""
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


# ── experiment runner ──────────────────────────────────────────────────────

def run_experiment(
    mode: str,
    cfg: dict,
    results_root: Path,
    device: torch.device,
    dataset_paths: dict,
    experiment_name: str,
    seed: int,
    metadata_csv: str,
    aggregate_tracks: bool = False,
    aggregation_method: str = "mean_probs",
):
    npz_path = dataset_paths[mode]
    if not npz_path.exists():
        log.warning(f"Dataset not found: {npz_path}  — skipping {mode}")
        return

    log.info(f"=== Experiment: {experiment_name} (mode={mode}) ===")

    scaler_t = StandardScaler() if mode != "phrase" else None
    scaler_p = StandardScaler() if mode in ("phrase", "hybrid") else None

    train_ds, val_ds, test_ds = make_split_datasets(
        npz_path,
        scaler_temporal=scaler_t,
        scaler_phrase=scaler_p,
        fit_scaler=True,
    )

    log.info(f"  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    train_dl, val_dl, test_dl = make_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
    )

    data        = dict(np.load(npz_path, allow_pickle=True))
    class_names = list(data["class_names"].astype(str))
    n_classes   = len(class_names)
    y_train     = train_ds.y.numpy()

    in_ch  = IN_CHANNELS.get(mode)
    p_dim  = PHRASE_DIM if mode in ("phrase", "hybrid") else None
    model  = build_model(mode, n_classes, in_ch, p_dim, cfg["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  Model params: {n_params:,}")

    weights   = compute_class_weights(y_train, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=cfg["lr_patience"],
                                  factor=cfg["lr_factor"], min_lr=cfg["min_lr"])

    out_dir = results_root / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── training loop: checkpoint on val_loss (matches confirmed baseline) ──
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

        log.info(
            f"  [{mode}] ep{epoch:03d}  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.4f}  "
            f"lr={current_lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            log.info(f"  \u2713 New best checkpoint (val_loss={val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= cfg["patience"]:
                log.info(f"  Early stopping at epoch {epoch}")
                break

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if scaler_t is not None:
        with open(out_dir / "scaler_temporal.pkl", "wb") as f:
            pickle.dump(scaler_t, f)
    if scaler_p is not None:
        with open(out_dir / "scaler_phrase.pkl", "wb") as f:
            pickle.dump(scaler_p, f)

    # ── final evaluation: load best checkpoint, run full eval ONCE ─────────
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))

    # Segment-level (standardized, always produced)
    val_result = full_evaluate(
        model=model, loader=val_dl, device=device,
        class_names=class_names, output_dir=out_dir, prefix="val_final",
    )
    test_result = full_evaluate(
        model=model, loader=test_dl, device=device,
        class_names=class_names, output_dir=out_dir, prefix=f"cnn_{mode}",
    )

    # Track-level (separate downstream stage, only if explicitly requested;
    # never affects the segment-level numbers above or checkpoint selection)
    if aggregate_tracks:
        evaluate_track_aggregated(
            y_true=test_result["y_true"],
            y_probs=test_result["y_probs"],
            track_ids=test_result["track_ids"],
            class_names=class_names,
            output_dir=out_dir,
            prefix=f"cnn_{mode}",
            method=aggregation_method,
        )

    # ── reproducibility artifacts ────────────────────────────────────────
    model_cfg = dict(mode=mode, in_channels=in_ch, phrase_dim=p_dim,
                     n_classes=n_classes, dropout=cfg["dropout"])
    with open(out_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)

    full_config = {
        "experiment_name": experiment_name,
        "metadata_csv": str(metadata_csv),
        "n_classes": n_classes,
        "class_names": class_names,
        "segment_length": cfg["segment_length"],
        "overlap": cfg["overlap"],
        "overlap_length": cfg["overlap_length"],
        "seed": seed,
        "batch_size": cfg["batch_size"],
        "learning_rate": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "max_epochs": cfg["max_epochs"],
        "patience": cfg["patience"],
        "dropout": cfg["dropout"],
        "features": FEATURE_NAMES.get(mode, []),
        "model": mode,
        "checkpoint_selection_metric": "val_loss",
        "evaluation_level": "segment",
        "track_aggregation": {
            "enabled": aggregate_tracks,
            "method": aggregation_method if aggregate_tracks else None,
        },
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(full_config, f, indent=2)

    log.info(f"  [DONE] {experiment_name} results saved to {out_dir}")


# ── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train main_model temporal CNN")
    parser.add_argument("--modes", nargs="+",
                        default=["static", "movement", "phrase", "hybrid"],
                        choices=["static", "movement", "phrase", "hybrid"])
    parser.add_argument("--feature_group", type=str, default=None,
                        choices=["static", "movement", "phrase", "hybrid"])

    parser.add_argument("--aggregate_tracks", action="store_true",
                        help="Additionally produce a track-level aggregated "
                             "evaluation. Does NOT affect checkpoint selection "
                             "or segment-level metrics.")
    parser.add_argument("--aggregation_method", type=str, default="mean_probs",
                        choices=["mean_probs", "majority_vote", "max_confidence", "weighted_mean"])

    parser.add_argument("--segment_length", type=int, default=60)
    parser.add_argument("--overlap", type=str, default="false", choices=["true", "false"])
    parser.add_argument("--overlap_length", type=int, default=0)

    parser.add_argument("--metadata_csv", type=str,
                        default="data/metadata/raga_16_dataset_frozen.csv",
                        help="Path to the metadata CSV actually used to build "
                             "the tensors being trained on. Recorded in "
                             "config.json for reproducibility. NOTE: this does "
                             "not re-run tensor building -- it must match "
                             "whatever metadata_csv was passed to "
                             "build_temporal_tensor_dataset.py.")

    # EXPERIMENT_NAME is now explicit and independent of folder location.
    # If omitted, a deterministic name is constructed from mode/segment/seed
    # -- NEVER from this file's directory path (see audit note at top).
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="Permanent identity of this experiment/result "
                             "(section 11 of project spec). If omitted, "
                             "defaults to '{mode}_16raga_{segment_length}sec_"
                             "{overlap_tag}_seed{seed}'.")

    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--tensor_dir",  type=Path, default=TENSOR_DIR)
    parser.add_argument("--batch_size",  type=int,   default=DEFAULT_CFG["batch_size"])
    parser.add_argument("--lr",          type=float, default=DEFAULT_CFG["lr"])
    parser.add_argument("--max_epochs",  type=int,   default=DEFAULT_CFG["max_epochs"])
    parser.add_argument("--patience",    type=int,   default=DEFAULT_CFG["patience"])
    parser.add_argument("--dropout",     type=float, default=DEFAULT_CFG["dropout"])
    parser.add_argument("--num_workers", type=int,   default=DEFAULT_CFG["num_workers"])
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--no_gpu",      action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    overlap = args.overlap.lower() == "true"
    overlap_tag = "with_overlap" if overlap else "no_overlap"

    dataset_paths = {
        m: (args.tensor_dir / f"temporal_{m}_{args.segment_length}sec_{overlap_tag}.npz")
        for m in ("static", "movement", "phrase", "hybrid")
    }

    device = torch.device("cpu" if args.no_gpu or not torch.cuda.is_available() else "cuda")
    log.info(f"Device: {device}  |  Seed: {args.seed}")

    cfg = {
        **DEFAULT_CFG,
        "batch_size": args.batch_size, "lr": args.lr,
        "max_epochs": args.max_epochs, "patience": args.patience,
        "dropout": args.dropout, "num_workers": args.num_workers,
        "segment_length": args.segment_length,
        "overlap": overlap,
        "overlap_length": args.overlap_length,
    }

    modes = [args.feature_group] if args.feature_group is not None else args.modes

    for mode in modes:
        experiment_name = args.experiment_name or (
            f"{mode}_16raga_{args.segment_length}sec_{overlap_tag}_seed{args.seed}"
        )
        # If running multiple modes with an explicit shared experiment_name,
        # disambiguate per-mode so results don't collide.
        if args.experiment_name is not None and len(modes) > 1:
            experiment_name = f"{args.experiment_name}_{mode}"

        run_experiment(
            mode=mode,
            cfg=cfg,
            results_root=args.results_dir,
            device=device,
            dataset_paths=dataset_paths,
            experiment_name=experiment_name,
            seed=args.seed,
            metadata_csv=args.metadata_csv,
            aggregate_tracks=args.aggregate_tracks,
            aggregation_method=args.aggregation_method,
        )


if __name__ == "__main__":
    main()