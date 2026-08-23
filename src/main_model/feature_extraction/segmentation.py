"""
src/main_model/feature_extraction/segmentation.py

Segment full-track temporal npz files into variable-length windows
with optional overlap.

Input:
    data/interim/npz_features_temporal/

Output:
    data/processed/temporal_features_{segment_length}sec_{with/no}_overlap/

Examples:
    temporal_features_60sec_no_overlap/
    temporal_features_300sec_with_overlap/

AUDIT NOTE: Only change from the uploaded file is the import path, updated
from `src.temporal_track_aggregation.feature_extraction.temporal_feature_utils`
to `src.main_model.kfold.feature_extraction.temporal_feature_utils`, per the
main_model folder-rename workflow. All slicing/segmentation logic is
unchanged.
"""

import argparse
import logging
from pathlib import Path

import numpy as np

from src.main_model.feature_extraction.temporal_feature_utils import (
    clean_array,
    load_npz_safe,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

INPUT_DIR = Path("data/interim/npz_features_temporal")

# 10ms frames
FRAMES_PER_SECOND = 100

# ============================================================
# KEYS
# ============================================================

SCALAR_KEYS = [
    "pitch", "velocity", "energy", "tonic",
    "delta_pitch", "abs_delta_pitch", "acceleration", "direction",
    "curvature", "turning_point", "local_slope", "local_slope_variance",
    "turning_point_density", "oscillation_rate", "oscillation_amplitude",
    "sustain_duration", "transition_density", "pitch_movement_energy",
    "ascending_ratio", "descending_ratio", "stable_note_ratio",
    "contour_complexity", "local_contour_entropy",
    "quantized_pitch_transition", "tonic_relative_pitch_bin",
    "gamaka_intensity", "melodic_motion_smoothness",
    "zcr_derivative", "peak_trough_prominence",
]

MATRIX_KEYS = {
    "harmonic": 10,
    "windowed_movement_stats": 5,
}

FLAT_KEYS = [
    "transition_probability_matrix",
    "ngram_counts",
    "contour_segment_embeddings",
]

# ============================================================
# HELPERS
# ============================================================

def get_output_dir(
    segment_length_sec: int,
    overlap: bool,
) -> Path:

    overlap_tag = "with_overlap" if overlap else "no_overlap"

    output_dir = Path(
        f"data/processed/temporal_features_{segment_length_sec}sec_{overlap_tag}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def compute_step_size(
    segment_frames: int,
    overlap: bool,
    overlap_frames: int,
) -> int:

    if not overlap:
        return segment_frames

    if overlap_frames >= segment_frames:
        raise ValueError(
            "overlap_frames must be smaller than segment_frames"
        )

    return segment_frames - overlap_frames


def slice_1d(
    arr: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray | None:

    if len(arr) < end:
        return None

    return arr[start:end]


def slice_2d(
    arr: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray | None:

    if arr.shape[0] < end:
        return None

    return arr[start:end]


# ============================================================
# SEGMENT TRACK
# ============================================================

def segment_track(
    data: dict,
    track_stem: str,
    output_dir: Path,
    segment_frames: int,
    overlap: bool,
    overlap_frames: int,
):

    if "pitch" not in data:
        log.warning(f"Skipping {track_stem}: missing pitch")
        return 0

    pitch = np.array(data["pitch"]).ravel()

    total_frames = len(pitch)

    if total_frames < segment_frames:
        log.warning(
            f"{track_stem}: shorter than target segment length, skipping"
        )
        return 0

    step_size = compute_step_size(
        segment_frames=segment_frames,
        overlap=overlap,
        overlap_frames=overlap_frames,
    )

    starts = list(range(0, total_frames - segment_frames + 1, step_size))

    saved = 0

    for seg_idx, start in enumerate(starts):

        end = start + segment_frames

        seg_data = {}

        # ====================================================
        # 1D FEATURES
        # ====================================================

        for key in SCALAR_KEYS:

            if key not in data:
                continue

            arr = np.array(data[key])

            # tonic can be scalar
            if arr.ndim == 0 or len(arr.ravel()) == 1:
                seg_data[key] = clean_array(arr.ravel()[:1])
                continue

            arr = arr.ravel()

            sliced = slice_1d(arr, start, end)

            if sliced is None:
                continue

            seg_data[key] = clean_array(sliced)

        # ====================================================
        # 2D FEATURES
        # ====================================================

        for key, expected_dim in MATRIX_KEYS.items():

            if key not in data:
                continue

            arr = np.array(data[key])

            if arr.ndim != 2:
                log.warning(
                    f"{track_stem} key '{key}' invalid ndim={arr.ndim}"
                )
                continue

            if arr.shape[1] != expected_dim:
                log.warning(
                    f"{track_stem} key '{key}' expected dim "
                    f"{expected_dim}, got {arr.shape[1]}"
                )
                continue

            sliced = slice_2d(arr, start, end)

            if sliced is None:
                continue

            seg_data[key] = clean_array(sliced)

        # ====================================================
        # GLOBAL FEATURES
        # ====================================================

        for key in FLAT_KEYS:

            if key not in data:
                continue

            seg_data[key] = np.array(data[key])

        # ====================================================
        # METADATA
        # ====================================================

        seg_data["segment_index"] = seg_idx
        seg_data["start_frame"] = start
        seg_data["end_frame"] = end

        seg_data["start_time_sec"] = start / FRAMES_PER_SECOND
        seg_data["end_time_sec"] = end / FRAMES_PER_SECOND

        # ====================================================
        # SAVE
        # ====================================================

        seg_name = f"{track_stem}_seg{seg_idx:03d}.npz"

        out_path = output_dir / seg_name

        np.savez_compressed(out_path, **seg_data)

        saved += 1

    return saved


# ============================================================
# PROCESS ALL
# ============================================================

def process_all(
    input_dir: Path,
    output_dir: Path,
    segment_length_sec: int,
    overlap: bool,
    overlap_length_sec: int,
):

    npz_files = sorted(input_dir.glob("*.npz"))

    if not npz_files:
        log.error(f"No npz files found in {input_dir}")
        return

    segment_frames = segment_length_sec * FRAMES_PER_SECOND
    overlap_frames = overlap_length_sec * FRAMES_PER_SECOND

    total_segments = 0

    for npz_path in npz_files:

        track_stem = npz_path.stem

        log.info(f"Processing {track_stem}")

        try:
            data = load_npz_safe(npz_path)

        except IOError as e:
            log.error(str(e))
            continue

        n = segment_track(
            data=data,
            track_stem=track_stem,
            output_dir=output_dir,
            segment_frames=segment_frames,
            overlap=overlap,
            overlap_frames=overlap_frames,
        )

        log.info(f"  Saved {n} segments")

        total_segments += n

    log.info(f"Done. Total segments saved: {total_segments}")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Segment temporal NPZ feature files"
    )

    parser.add_argument(
        "--input_dir",
        type=Path,
        default=INPUT_DIR,
    )

    parser.add_argument(
        "--segment_length",
        type=int,
        required=True,
        help="Segment length in seconds",
    )

    parser.add_argument(
        "--overlap",
        type=str,
        default="false",
        choices=["true", "false"],
    )

    parser.add_argument(
        "--overlap_length",
        type=int,
        default=0,
        help="Overlap length in seconds",
    )

    args = parser.parse_args()

    overlap = args.overlap.lower() == "true"

    output_dir = get_output_dir(
        segment_length_sec=args.segment_length,
        overlap=overlap,
    )

    process_all(
        input_dir=args.input_dir,
        output_dir=output_dir,
        segment_length_sec=args.segment_length,
        overlap=overlap,
        overlap_length_sec=args.overlap_length,
    )


if __name__ == "__main__":
    main()
