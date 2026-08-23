# feature_importance.py
#
# Integrated Gradients feature importance, ported from the
# temporal_track_aggregation_feature_imp implementation. Logic is unchanged
# from the uploaded version -- only the two things noted below were added.
#
# AUDIT: channel-ordering assumption VERIFIED (not just asserted by count).
# The uploaded file itself flagged this as unconfirmed: "The one thing NOT
# verifiable from these two files alone is whether build_temporal_tensor_
# dataset.py concatenates channels in this same order." I now have that
# file and checked directly:
#   build_static_tensor()   concatenates [pitch, velocity, energy, harmonic(10)]
#   build_movement_tensor() concatenates [12 MOVEMENT_SCALAR features in
#                            the exact order below, then windowed_movement_stats(5)]
#   hybrid                  concatenates [static_tensor, movement_tensor]
# This matches STATIC_FEATURES_TEMPORAL / MOVEMENT_FEATURES_TEMPORAL below
# exactly, in the same order. The uploaded file's uncertainty is resolved --
# channel names are correctly aligned to actual tensor columns.
#
# METHODOLOGICAL NOTES (flagged, not silently accepted -- see chat):
#   1. For hybrid mode, only the 30 temporal channels are attributed;
#      `phrase` is held fixed as a constant input throughout Integrated
#      Gradients, so the 321 phrase features receive NO importance score,
#      by construction -- not because they're unimportant.
#   2. Attribution target is the model's PREDICTED class, not the true
#      label -- this measures what drove the model's actual decision,
#      right or wrong, not what should matter for a correct answer.
#   3. Operates on already-StandardScaler-transformed tensors (i.e. the
#      same scaled space the model actually sees), which is the correct
#      choice for comparing importance across channels of different
#      original units/scales.
#   4. IG baseline is an all-zero tensor in scaled space, which corresponds
#      to the per-channel training-set MEAN (not "zero signal") since the
#      scaler standardizes to mean 0 -- a defensible baseline for this
#      normalization scheme.
#   5. Computed on the TEST set only, as a post-hoc descriptive analysis
#      after final evaluation -- never used for model selection or
#      hyperparameter choices, so it does not introduce leakage into
#      training. If this analysis is ever fed back into feature selection
#      for a future model, that WOULD become leakage -- flagging so it
#      isn't done casually later.

import csv
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


# ── real per-channel feature name lists (order verified, see header) ───────

STATIC_FEATURES_TEMPORAL = [
    "pitch",
    "velocity",
    "energy",
    "harmonic",      # expands to harmonic_0 .. harmonic_9  (shape (T, 10))
    # "tonic" intentionally excluded -- scalar (), not a per-timestep channel.
]

MOVEMENT_FEATURES_TEMPORAL = [
    "delta_pitch",
    "abs_delta_pitch",
    "acceleration",
    "direction",
    "curvature",
    "local_slope",
    "local_slope_variance",
    "oscillation_rate",
    "oscillation_amplitude",
    "pitch_movement_energy",
    "gamaka_intensity",
    "melodic_motion_smoothness",
    "windowed_movement_stats",   # expands to windowed_movement_stats_0..4
    # Everything past this point in feature_groups.py's MOVEMENT_FEATURES is
    # marked "Temporarily disabled" and intentionally excluded here to match
    # IN_CHANNELS["movement"] == 17.
]

_FEATURE_CHANNEL_WIDTH = {
    "pitch": 1, "velocity": 1, "energy": 1, "harmonic": 10,
    "delta_pitch": 1, "abs_delta_pitch": 1, "acceleration": 1, "direction": 1,
    "curvature": 1, "local_slope": 1, "local_slope_variance": 1,
    "oscillation_rate": 1, "oscillation_amplitude": 1,
    "pitch_movement_energy": 1, "gamaka_intensity": 1,
    "melodic_motion_smoothness": 1, "windowed_movement_stats": 5,
}


def _expand_channel_names(feature_list: list[str]) -> list[str]:
    names: list[str] = []
    for feat in feature_list:
        width = _FEATURE_CHANNEL_WIDTH.get(feat, 1)
        if width == 1:
            names.append(feat)
        else:
            names.extend(f"{feat}_{i}" for i in range(width))
    return names


STATIC_CHANNEL_NAMES   = _expand_channel_names(STATIC_FEATURES_TEMPORAL)
MOVEMENT_CHANNEL_NAMES = _expand_channel_names(MOVEMENT_FEATURES_TEMPORAL)
HYBRID_CHANNEL_NAMES   = STATIC_CHANNEL_NAMES + MOVEMENT_CHANNEL_NAMES

FEATURE_NAMES_BY_MODE = {
    "static":   STATIC_CHANNEL_NAMES,
    "movement": MOVEMENT_CHANNEL_NAMES,
    "hybrid":   HYBRID_CHANNEL_NAMES,
    # "phrase" intentionally omitted -- no temporal channels to name.
}


def _resolve_feature_names(mode: Optional[str], num_channels: int) -> list[str]:
    """Look up real feature names for `mode`, verified against actual channel
    count. Falls back to generic channel_i names (with a warning) on any
    mismatch -- never silently truncates/pads."""
    names = FEATURE_NAMES_BY_MODE.get(mode) if mode else None
    if names is not None and len(names) == num_channels:
        return list(names)

    if names is not None:
        log.warning(
            f"Feature importance: resolved {len(names)} feature names for "
            f"mode='{mode}' but the model has {num_channels} input channels. "
            f"Falling back to generic channel_i names -- re-check the "
            f"feature lists in feature_importance.py against IN_CHANNELS."
        )
    else:
        log.warning(
            f"Feature importance: no feature-name list for mode='{mode}'. "
            f"Falling back to generic channel_i names."
        )
    return [f"channel_{i}" for i in range(num_channels)]


# ── Integrated Gradients ────────────────────────────────────────────────────

def _integrated_gradients_temporal(
    model: torch.nn.Module,
    temporal: torch.Tensor,
    phrase: Optional[torch.Tensor],
    target: torch.Tensor,
    steps: int = 50,
) -> torch.Tensor:
    """IG attribution w.r.t. `temporal` only (phrase held fixed -- see
    module-level note on hybrid mode). Baseline is an all-zero tensor.
    Returns a tensor shaped like `temporal`: (B, C, T)."""
    baseline = torch.zeros_like(temporal)
    accumulated_grads = torch.zeros_like(temporal)

    for step in range(steps):
        alpha = step / max(steps - 1, 1)
        interpolated = baseline + alpha * (temporal - baseline)
        interpolated = interpolated.detach().clone().requires_grad_(True)

        logits = model(temporal=interpolated, phrase=phrase)
        selected = logits.gather(1, target.unsqueeze(1)).squeeze(1)

        grads = torch.autograd.grad(selected.sum(), interpolated)[0]
        accumulated_grads = accumulated_grads + grads

    avg_grads = accumulated_grads / steps
    attributions = (temporal - baseline) * avg_grads
    return attributions.detach()


def compute_feature_importance(
    model:       torch.nn.Module,
    loader:      DataLoader,
    device:      torch.device,
    in_channels: Optional[int],
    output_dir:  Path,
    prefix:      str,
    mode:        Optional[str] = None,
    ig_steps:    int = 50,
) -> Optional[dict]:
    """Compute Integrated Gradients feature importance on the TEST SET.

    Runs as a separate pass after normal evaluation. Attributes each sample
    to the class the model actually PREDICTED. Aggregates via
    mean(abs(attribution)) over time and across samples per channel.
    Returns None (with a warning logged) if `mode` has no temporal input
    channels (e.g. "phrase").
    """
    if in_channels is None:
        log.warning(f"[{prefix}] Skipping feature importance: mode has no temporal channels.")
        return None

    log.info("Computing feature importance (Integrated Gradients) on test set...")

    model.eval()
    feature_names = _resolve_feature_names(mode, in_channels)

    running_abs_sum: Optional[torch.Tensor] = None
    running_count = 0

    for batch in loader:
        temporal = batch.get("temporal")
        phrase   = batch.get("phrase")

        if temporal is None:
            log.warning(f"[{prefix}] Skipping feature importance: batch has no temporal tensor.")
            return None

        temporal = temporal.to(device)
        if phrase is not None:
            phrase = phrase.to(device)

        with torch.no_grad():
            logits = model(temporal=temporal, phrase=phrase)
            target = logits.argmax(dim=1)

        attributions = _integrated_gradients_temporal(model, temporal, phrase, target, steps=ig_steps)
        abs_attr = attributions.abs()  # (B, C, T)

        batch_sum = abs_attr.sum(dim=(0, 2))  # (C,)
        running_abs_sum = batch_sum if running_abs_sum is None else running_abs_sum + batch_sum
        running_count += abs_attr.shape[0] * abs_attr.shape[2]

    if running_abs_sum is None or running_count == 0:
        log.warning(f"[{prefix}] No test samples found for feature importance.")
        return None

    importance = (running_abs_sum / running_count).cpu().numpy()
    total = importance.sum()
    normalized = importance / total if total > 0 else importance

    order = np.argsort(-importance)
    ranked = [
        dict(rank=int(rank + 1), feature=feature_names[i],
             importance=float(importance[i]), normalized_importance=float(normalized[i]))
        for rank, i in enumerate(order)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{prefix}_feature_importance.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "feature", "importance", "normalized_importance"])
        writer.writeheader()
        writer.writerows(ranked)

    json_path = output_dir / f"{prefix}_feature_importance.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)

    _save_feature_importance_png(ranked, output_dir / f"{prefix}_feature_importance.png")

    log.info(f"Feature importance saved to {csv_path}")
    for row in ranked[:15]:
        log.info(f"{row['rank']}. {row['feature']:<28} {row['normalized_importance']:.4f}")

    return dict(csv_path=str(csv_path), json_path=str(json_path), ranked=ranked)


def _save_feature_importance_png(ranked: list[dict], out_path: Path, top_k: int = 25):
    """Added: bar chart of top-k features. Was not in the uploaded file
    (only CSV/JSON were saved) -- added to match the result-directory spec
    (feature_importance.png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = ranked[:top_k]
    names = [r["feature"] for r in top][::-1]
    values = [r["normalized_importance"] for r in top][::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, len(top) * 0.3)))
    ax.barh(names, values)
    ax.set_xlabel("Normalized importance")
    ax.set_title(f"Top {len(top)} features (Integrated Gradients)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)