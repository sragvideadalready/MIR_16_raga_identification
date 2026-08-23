# src/main_model/feature_extraction/temporal_feature_utils.py
#
# AUDIT NOTE: Content unchanged from uploaded file. Only `clean_array` and
# `load_npz_safe` are actually used elsewhere in this model's pipeline
# (segmentation.py). The remaining helpers (segment_1d/segment_2d/
# aggregate_1d/aggregate_2d/aggregate_embeddings/num_full_segments/naming
# helpers) appear to be dead code within this model folder -- they assume a
# fixed FRAMES_PER_SEGMENT=6000 and are not called by segmentation.py (which
# has its own general-purpose slice_1d/slice_2d supporting arbitrary segment
# lengths) or by the tensor builder. Flagging rather than deleting, per your
# instruction not to assume -- please confirm whether these are used by code
# outside what was uploaded (e.g. the legacy build_training_matrix_temporal.py
# path) before they're removed.

import numpy as np
from scipy.stats import skew, kurtosis

FRAMES_PER_SEGMENT = 6000


def load_npz_safe(path):
    """Load npz, return dict or raise with path info."""
    try:
        return dict(np.load(path, allow_pickle=True))
    except Exception as e:
        raise IOError(f"Failed to load {path}: {e}")


def clean_array(arr):
    """Replace NaN/Inf with 0."""
    arr = np.array(arr, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr


def segment_1d(arr, seg_idx):
    """Slice (T,) array for segment index; returns None if incomplete."""
    start = seg_idx * FRAMES_PER_SEGMENT
    end = start + FRAMES_PER_SEGMENT
    if end > len(arr):
        return None
    return arr[start:end]


def segment_2d(arr, seg_idx):
    """Slice (T, D) array for segment index; returns None if incomplete."""
    start = seg_idx * FRAMES_PER_SEGMENT
    end = start + FRAMES_PER_SEGMENT
    if end > arr.shape[0]:
        return None
    return arr[start:end]


def num_full_segments(arr):
    """Number of complete 6000-frame segments in array."""
    return len(arr) // FRAMES_PER_SEGMENT


def aggregate_1d(arr):
    """Compute statistics for a (T,) array."""
    arr = arr.astype(np.float64)
    return np.array([
        np.mean(arr),
        np.std(arr),
        np.median(arr),
        np.min(arr),
        np.max(arr),
        np.percentile(arr, 25),
        np.percentile(arr, 75),
        np.mean(arr ** 2),
    ], dtype=np.float32)


def aggregate_2d(arr):
    """Aggregate (T, D) by applying aggregate_1d to each column."""
    return np.concatenate([aggregate_1d(arr[:, d]) for d in range(arr.shape[1])])


def aggregate_embeddings(arr):
    """Pool (N_segments, 50) -> (150,) via mean/std/max."""
    return np.concatenate([
        arr.mean(axis=0),
        arr.std(axis=0),
        arr.max(axis=0),
    ]).astype(np.float32)


STAT_SUFFIXES = ["mean", "std", "median", "min", "max", "p25", "p75", "energy"]


def names_1d(feat):
    return [f"{feat}_{s}" for s in STAT_SUFFIXES]


def names_2d(feat, n_dims):
    return [f"{feat}_dim{d}_{s}" for d in range(n_dims) for s in STAT_SUFFIXES]


def names_embeddings(feat, embed_dim=50):
    names = []
    for pool in ["mean", "std", "max"]:
        names += [f"{feat}_{pool}_{i}" for i in range(embed_dim)]
    return names
