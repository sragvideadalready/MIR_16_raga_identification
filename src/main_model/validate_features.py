# src/main_model/validate_features.py
#
# AUDIT NOTE -- important schema mismatch found and NOT silently fixed:
#
# The uploaded validate_features.py validates npz files with keys
# "feature_vector" / "feature_names", defaulting to
# data/processed/aggregated_temporal_features_60sec. That schema does not
# match either of the two npz formats actually produced by this pipeline:
#   (a) per-segment files from segmentation.py -- raw per-key arrays like
#       "pitch", "harmonic", "windowed_movement_stats", etc.
#   (b) the assembled tensor files from build_temporal_tensor_dataset.py --
#       "X_temporal", "X_phrase", "y", "splits", "class_names", "track_ids".
#
# UNKNOWN / NEEDS CONFIRMATION: I don't have enough information to determine
# whether the original "feature_vector"/"feature_names" schema belongs to a
# separate, earlier pipeline stage you haven't shown me, or whether it's
# simply stale. Per your instruction not to assume, I have:
#   1. Kept the original functions UNCHANGED under a `legacy_` prefix, so
#      nothing is deleted or silently reinterpreted.
#   2. Added new validators (`validate_segment_npz`, `validate_tensor_npz`)
#      that actually check the schemas your current pipeline produces, since
#      a validation script that can't validate any real file in the pipeline
#      isn't useful as-is.
#
# CLI: choose which schema to validate with --schema {legacy,segment,tensor}.
# Default is "segment" (per-track segmented files), since that's the stage
# most likely to need day-to-day validation (checking for NaN/Inf/corrupt
# files right after segmentation, before spending time building tensors).

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# LEGACY validator -- UNCHANGED from the uploaded file. Targets a
# "feature_vector"/"feature_names" schema not currently produced anywhere
# in this pipeline. Kept only so nothing is silently discarded.
# ═══════════════════════════════════════════════════════════════════════════

LEGACY_REQUIRED_KEYS = ["feature_vector", "feature_names"]


def legacy_validate_file(npz_path: Path, expected_dim: int = None):
    """Validate a single aggregated npz (feature_vector/feature_names schema).
    Returns (is_valid, issues)."""
    issues = []

    try:
        data = dict(np.load(npz_path, allow_pickle=True))
    except Exception as e:
        return False, [f"Corrupted file: {e}"]

    for k in LEGACY_REQUIRED_KEYS:
        if k not in data:
            issues.append(f"Missing key: {k}")

    if "feature_vector" not in data:
        return False, issues

    vec = data["feature_vector"]

    if vec.ndim != 1:
        issues.append(f"feature_vector ndim={vec.ndim}, expected 1")

    if expected_dim is not None and vec.shape[0] != expected_dim:
        issues.append(f"Dim mismatch: got {vec.shape[0]}, expected {expected_dim}")

    n_nan = np.sum(np.isnan(vec))
    n_inf = np.sum(np.isinf(vec))
    if n_nan > 0:
        issues.append(f"NaNs: {n_nan}")
    if n_inf > 0:
        issues.append(f"Infs: {n_inf}")

    if "feature_names" in data:
        n_names = len(data["feature_names"])
        if n_names != vec.shape[0]:
            issues.append(f"feature_names length {n_names} != vector dim {vec.shape[0]}")

    return len(issues) == 0, issues


def legacy_validate_all(input_dir: Path, fix_nan: bool = False):
    """Validate all npz files under the legacy feature_vector schema."""
    npz_files = sorted(input_dir.glob("*.npz"))
    if not npz_files:
        log.error(f"No npz files in {input_dir}")
        return

    dims = []
    n_valid = n_invalid = 0
    expected_dim = None

    for npz_path in npz_files:
        try:
            data = dict(np.load(npz_path, allow_pickle=True))
            if "feature_vector" in data:
                dims.append(data["feature_vector"].shape[0])
        except Exception:
            pass

    if dims:
        dim_counts = Counter(dims)
        expected_dim, _ = dim_counts.most_common(1)[0]
        log.info(f"Most common feature dim: {expected_dim}  (across {len(dims)} files)")

    for npz_path in npz_files:
        valid, issues = legacy_validate_file(npz_path, expected_dim)
        if valid:
            n_valid += 1
        else:
            n_invalid += 1
            log.warning(f"INVALID {npz_path.name}: {'; '.join(issues)}")

            if fix_nan and ("NaN" in " ".join(issues) or "Inf" in " ".join(issues)):
                try:
                    data = dict(np.load(npz_path, allow_pickle=True))
                    vec = data["feature_vector"]
                    vec = np.where(np.isfinite(vec), vec, 0.0)
                    data["feature_vector"] = vec
                    np.savez_compressed(npz_path, **data)
                    log.info(f"  Fixed NaN/Inf in {npz_path.name}")
                except Exception as e:
                    log.error(f"  Could not fix {npz_path.name}: {e}")

    log.info(f"Validation complete. Valid={n_valid}  Invalid={n_invalid}")
    return n_valid, n_invalid


# ═══════════════════════════════════════════════════════════════════════════
# NEW: validator for per-track SEGMENT npz files (segmentation.py output)
# ═══════════════════════════════════════════════════════════════════════════

# Keys expected on a segment npz, mirroring segmentation.py's SCALAR_KEYS /
# MATRIX_KEYS / FLAT_KEYS. Not all keys are required on every file (upstream
# feature extraction may not populate all of them), but at minimum "pitch"
# must be present since segmentation.py itself requires it to segment a track.
SEGMENT_REQUIRED_KEYS = ["pitch", "segment_index", "start_frame", "end_frame"]
SEGMENT_MATRIX_DIMS = {"harmonic": 10, "windowed_movement_stats": 5}


def validate_segment_npz_file(npz_path: Path):
    """Validate a single per-segment npz produced by segmentation.py.
    Returns (is_valid, issues)."""
    issues = []
    try:
        data = dict(np.load(npz_path, allow_pickle=True))
    except Exception as e:
        return False, [f"Corrupted file: {e}"]

    for k in SEGMENT_REQUIRED_KEYS:
        if k not in data:
            issues.append(f"Missing required key: {k}")

    for key, expected_dim in SEGMENT_MATRIX_DIMS.items():
        if key in data:
            arr = np.asarray(data[key])
            if arr.ndim != 2 or arr.shape[1] != expected_dim:
                issues.append(f"{key}: expected shape (T, {expected_dim}), got {arr.shape}")

    # NaN/Inf check across all numeric array-valued keys
    for key, val in data.items():
        arr = np.asarray(val)
        if not np.issubdtype(arr.dtype, np.number):
            continue
        if arr.size == 0:
            continue
        n_nan = int(np.sum(np.isnan(arr)))
        n_inf = int(np.sum(np.isinf(arr)))
        if n_nan > 0:
            issues.append(f"{key}: {n_nan} NaNs")
        if n_inf > 0:
            issues.append(f"{key}: {n_inf} Infs")

    return len(issues) == 0, issues


def validate_segment_npz(input_dir: Path, fix_nan: bool = False):
    """Validate all per-segment npz files in a directory."""
    npz_files = sorted(input_dir.glob("*.npz"))
    if not npz_files:
        log.error(f"No npz files in {input_dir}")
        return 0, 0

    n_valid = n_invalid = 0
    for npz_path in npz_files:
        valid, issues = validate_segment_npz_file(npz_path)
        if valid:
            n_valid += 1
        else:
            n_invalid += 1
            log.warning(f"INVALID {npz_path.name}: {'; '.join(issues)}")
            if fix_nan and any("NaN" in i or "Inf" in i for i in issues):
                try:
                    data = dict(np.load(npz_path, allow_pickle=True))
                    for key, val in data.items():
                        arr = np.asarray(val)
                        if np.issubdtype(arr.dtype, np.number):
                            data[key] = np.where(np.isfinite(arr), arr, 0.0)
                    np.savez_compressed(npz_path, **data)
                    log.info(f"  Fixed NaN/Inf in {npz_path.name}")
                except Exception as e:
                    log.error(f"  Could not fix {npz_path.name}: {e}")

    log.info(f"[segment schema] Valid={n_valid}  Invalid={n_invalid}")
    return n_valid, n_invalid


# ═══════════════════════════════════════════════════════════════════════════
# NEW: validator for assembled TENSOR npz files (build_temporal_tensor_dataset.py output)
# ═══════════════════════════════════════════════════════════════════════════

def validate_tensor_npz(npz_path: Path):
    """Validate a single temporal_{mode}_{sec}sec_{overlap}.npz file.
    Checks required keys, shape consistency across arrays, NaN/Inf, and
    that splits only contain {train, val, test}. Returns (is_valid, issues)."""
    issues = []
    try:
        data = dict(np.load(npz_path, allow_pickle=True))
    except Exception as e:
        return False, [f"Corrupted file: {e}"]

    required = ["y", "ids", "track_ids", "splits", "class_names"]
    for k in required:
        if k not in data:
            issues.append(f"Missing required key: {k}")
    if issues:
        return False, issues

    n = len(data["y"])
    for k in ("ids", "track_ids", "splits"):
        if len(data[k]) != n:
            issues.append(f"Length mismatch: y has {n}, {k} has {len(data[k])}")

    valid_splits = {"train", "val", "test"}
    found_splits = set(np.unique(data["splits"]).tolist())
    unexpected = found_splits - valid_splits
    if unexpected:
        issues.append(f"Unexpected split values: {unexpected}")

    has_temporal = "X_temporal" in data
    has_phrase = "X_phrase" in data
    if not has_temporal and not has_phrase:
        issues.append("Neither X_temporal nor X_phrase present")

    if has_temporal:
        xt = data["X_temporal"]
        if xt.shape[0] != n:
            issues.append(f"X_temporal first dim {xt.shape[0]} != n={n}")
        if np.isnan(xt).any():
            issues.append(f"X_temporal contains {int(np.isnan(xt).sum())} NaNs")
        if np.isinf(xt).any():
            issues.append(f"X_temporal contains {int(np.isinf(xt).sum())} Infs")

    if has_phrase:
        xp = data["X_phrase"]
        if xp.shape[0] != n:
            issues.append(f"X_phrase first dim {xp.shape[0]} != n={n}")
        if np.isnan(xp).any():
            issues.append(f"X_phrase contains {int(np.isnan(xp).sum())} NaNs")
        if np.isinf(xp).any():
            issues.append(f"X_phrase contains {int(np.isinf(xp).sum())} Infs")

    # class label range check
    n_classes = len(data["class_names"])
    if data["y"].min() < 0 or data["y"].max() >= n_classes:
        issues.append(
            f"y labels out of range for {n_classes} classes "
            f"(min={data['y'].min()}, max={data['y'].max()})"
        )

    # split-level track-disjointness check (defense-in-depth; the real
    # guarantee must come from how the metadata CSV split was generated)
    track_to_splits = {}
    for tid, sp in zip(data["track_ids"], data["splits"]):
        track_to_splits.setdefault(str(tid), set()).add(str(sp))
    leaking = {t: s for t, s in track_to_splits.items() if len(s) > 1}
    if leaking:
        issues.append(
            f"SPLIT LEAKAGE: {len(leaking)} track(s) appear in more than one "
            f"split, e.g. {list(leaking.items())[:3]}"
        )

    return len(issues) == 0, issues


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Validate feature/tensor npz files")
    parser.add_argument("--input_dir", type=Path,
                        default=Path("data/processed/temporal_features_60sec_no_overlap"))
    parser.add_argument("--schema", type=str, default="segment",
                        choices=["legacy", "segment", "tensor"],
                        help="'legacy' = old feature_vector/feature_names schema "
                             "(kept unchanged, likely orphaned -- see audit note). "
                             "'segment' = per-track segmented npz (segmentation.py "
                             "output). 'tensor' = assembled temporal_{mode}_*.npz "
                             "(build_temporal_tensor_dataset.py output, validates "
                             "a single file, --input_dir treated as a directory "
                             "to glob *.npz from).")
    parser.add_argument("--fix_nan", action="store_true",
                        help="Zero-fill NaN/Inf in-place (legacy/segment schemas only)")
    args = parser.parse_args()

    if args.schema == "legacy":
        legacy_validate_all(args.input_dir, args.fix_nan)
    elif args.schema == "segment":
        validate_segment_npz(args.input_dir, args.fix_nan)
    elif args.schema == "tensor":
        npz_files = sorted(args.input_dir.glob("*.npz"))
        if not npz_files:
            log.error(f"No npz files in {args.input_dir}")
            return
        n_valid = n_invalid = 0
        for npz_path in npz_files:
            valid, issues = validate_tensor_npz(npz_path)
            if valid:
                n_valid += 1
                log.info(f"OK {npz_path.name}")
            else:
                n_invalid += 1
                log.warning(f"INVALID {npz_path.name}: {'; '.join(issues)}")
        log.info(f"[tensor schema] Valid={n_valid}  Invalid={n_invalid}")


if __name__ == "__main__":
    main()
