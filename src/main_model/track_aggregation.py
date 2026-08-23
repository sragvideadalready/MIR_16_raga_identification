"""
src/main_model/track_aggregation.py
====================================
Track-level prediction aggregation for Carnatic raga classification.

This module converts segment-level CNN predictions into track-level predictions
using several aggregation strategies. It is used exclusively at inference/evaluation
time and has no role in training.

AUDIT NOTE: This is the INTENTIONAL research modification this model folder
exists to test (segment-level baseline -> segment predictions aggregated to
track level). Content is unchanged from the uploaded file other than location.
Per the project's stated principle (track aggregation is a separate downstream
stage, must not silently enter the baseline), this module is now called ONLY
from evaluate.py's `evaluate_track_aggregated()`, and never from training-time
checkpoint selection (see train.py fix notes).

Pipeline context:
    audio
    -> fixed-length segments
    -> temporal feature tensors
    -> CNN predicts per-segment softmax probabilities
    -> [THIS MODULE] aggregates segment probs -> track prediction
    -> evaluation metrics computed

Dependencies:
    numpy, collections.defaultdict only.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

SUPPORTED_METHODS = ("mean_probs", "majority_vote", "max_confidence", "weighted_mean")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_inputs(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    track_ids: np.ndarray,
) -> None:
    """Validate shapes and semantic constraints of aggregation inputs.

    Parameters
    ----------
    y_true:
        Ground-truth class labels, shape (N,).
    y_probs:
        Softmax probability vectors, shape (N, num_classes).
    track_ids:
        Track identifiers per segment, shape (N,).

    Raises
    ------
    ValueError
        If any shape, dimensionality, or semantic constraint is violated.
    """
    if y_true.ndim != 1:
        raise ValueError(f"y_true must be 1-D, got shape {y_true.shape}.")
    if y_probs.ndim != 2:
        raise ValueError(f"y_probs must be 2-D (N, num_classes), got shape {y_probs.shape}.")
    if track_ids.ndim != 1:
        raise ValueError(f"track_ids must be 1-D, got shape {track_ids.shape}.")

    n = len(y_true)
    if len(y_probs) != n:
        raise ValueError(f"Length mismatch: y_true has {n} entries but y_probs has {len(y_probs)}.")
    if len(track_ids) != n:
        raise ValueError(f"Length mismatch: y_true has {n} entries but track_ids has {len(track_ids)}.")

    if n == 0:
        return

    num_classes = y_probs.shape[1]
    if num_classes < 1:
        raise ValueError(f"y_probs must have at least 1 class, got {num_classes}.")

    track_to_labels: Dict[object, set] = defaultdict(set)
    for label, tid in zip(y_true, track_ids):
        track_to_labels[tid].add(int(label))

    inconsistent = {
        tid: labels
        for tid, labels in track_to_labels.items()
        if len(labels) > 1
    }
    if inconsistent:
        detail = "; ".join(
            f"track '{tid}' has labels {sorted(labels)}"
            for tid, labels in inconsistent.items()
        )
        raise ValueError(
            f"All segments within a track must share the same ground-truth label. "
            f"Inconsistencies found: {detail}."
        )


# ---------------------------------------------------------------------------
# Internal grouping helper
# ---------------------------------------------------------------------------

def _group_by_track(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    track_ids: np.ndarray,
) -> tuple[list, list, list]:
    """Group segments by track, preserving a deterministic iteration order."""
    track_to_probs: Dict[object, List[np.ndarray]] = {}
    track_to_label: Dict[object, int] = {}

    for label, prob_vec, tid in zip(y_true, y_probs, track_ids):
        if tid not in track_to_probs:
            track_to_probs[tid] = []
            track_to_label[tid] = int(label)
        track_to_probs[tid].append(prob_vec)

    unique_tracks = list(track_to_probs.keys())
    track_probs_list = [np.array(track_to_probs[t]) for t in unique_tracks]
    track_labels_list = [track_to_label[t] for t in unique_tracks]

    return unique_tracks, track_probs_list, track_labels_list


# ---------------------------------------------------------------------------
# Aggregation strategies
# ---------------------------------------------------------------------------

def _agg_mean_probs(track_probs: np.ndarray) -> int:
    mean_probs = np.mean(track_probs, axis=0)
    return int(np.argmax(mean_probs))


def _agg_majority_vote(track_probs: np.ndarray) -> int:
    seg_preds = np.argmax(track_probs, axis=1)
    num_classes = track_probs.shape[1]
    votes = np.bincount(seg_preds, minlength=num_classes)
    return int(np.argmax(votes))


def _agg_max_confidence(track_probs: np.ndarray) -> int:
    confidences = np.max(track_probs, axis=1)
    best_seg_idx = int(np.argmax(confidences))
    return int(np.argmax(track_probs[best_seg_idx]))


def _agg_weighted_mean(track_probs: np.ndarray) -> int:
    confidences = np.max(track_probs, axis=1)
    total_confidence = confidences.sum()

    if total_confidence == 0.0:
        weights = np.ones(len(confidences), dtype=np.float64) / len(confidences)
    else:
        weights = confidences / total_confidence

    weighted_probs = np.dot(weights, track_probs)
    return int(np.argmax(weighted_probs))


_AGGREGATION_DISPATCH = {
    "mean_probs":    _agg_mean_probs,
    "majority_vote": _agg_majority_vote,
    "max_confidence": _agg_max_confidence,
    "weighted_mean": _agg_weighted_mean,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def aggregate_track_predictions(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    track_ids: np.ndarray,
    method: str = "mean_probs",
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate segment-level predictions into track-level predictions.

    See SUPPORTED_METHODS for aggregation strategies. Raises ValueError on
    any shape/length/semantic inconsistency or unknown method.
    """
    if method not in _AGGREGATION_DISPATCH:
        raise ValueError(
            f"Unknown aggregation method '{method}'. Supported methods: {SUPPORTED_METHODS}."
        )

    _validate_inputs(y_true, y_probs, track_ids)

    if len(y_true) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    unique_tracks, track_probs_list, track_labels_list = _group_by_track(
        y_true, y_probs, track_ids
    )

    aggregator = _AGGREGATION_DISPATCH[method]

    track_y_true: List[int] = []
    track_y_pred: List[int] = []

    for track_probs, label in zip(track_probs_list, track_labels_list):
        pred = aggregator(track_probs)
        track_y_true.append(label)
        track_y_pred.append(pred)

    return (
        np.array(track_y_true, dtype=np.int64),
        np.array(track_y_pred, dtype=np.int64),
    )


def aggregate_all_methods(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    track_ids: np.ndarray,
) -> Dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run all supported aggregation methods; useful for ablations."""
    return {
        method: aggregate_track_predictions(y_true, y_probs, track_ids, method=method)
        for method in SUPPORTED_METHODS
    }
