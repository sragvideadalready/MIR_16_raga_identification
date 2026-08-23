# src/main_model/build_temporal_tensor_dataset.py
#
# AUDIT NOTE -- change vs. the uploaded file:
#
# The default METADATA_CSV pointed to `raga_20_dataset_frozen.csv`. Since
# your project is explicitly moving to the 16-raga dataset (section 1 of the
# master prompt: "The metadata CSV will be updated to contain only these 16
# ragas"), leaving this default in place would silently rebuild tensors
# against the wrong metadata if someone forgot to pass --metadata_csv
# explicitly. Fixed default to raga_16_dataset_frozen.csv. This is still
# just a default -- always pass --metadata_csv explicitly for anything that
# matters, and confirm the actual 16-raga CSV lives at that exact path.
#
# Everything else (channel definitions, pooling, phrase-vector construction,
# 13/17/30/321 channel counts) is unchanged and matches your documented spec.
#
# No src.* imports in this file (standalone script), so no import-path
# changes were needed -- it's included here purely so src/main_model/ is
# self-contained per your instruction.

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────
BASE_SEGMENT_DIR = Path("data/processed")
# FIXED: was raga_20_dataset_frozen.csv -- stale 20-raga default. See audit
# note above. Confirm this exact filename matches your actual 16-raga CSV.
METADATA_CSV = Path("data/metadata/raga_16_dataset_frozen.csv")
OUTPUT_DIR   = Path("data/processed/temporal_tensors")

DOWNSAMPLE_FACTOR = 5
T_OUT = 6000 // DOWNSAMPLE_FACTOR  # 1200

# ── feature channel definitions ────────────────────────────────────────────
STATIC_SCALAR = ["pitch", "velocity", "energy"]
STATIC_MULTI  = [("harmonic", 10)]

MOVEMENT_SCALAR = [
    "delta_pitch", "abs_delta_pitch", "acceleration", "direction",
    "curvature", "local_slope", "local_slope_variance", "oscillation_rate",
    "oscillation_amplitude", "pitch_movement_energy", "gamaka_intensity",
    "melodic_motion_smoothness",
]
MOVEMENT_MULTI = [("windowed_movement_stats", 5)]

PHRASE_FLAT = {
    "transition_probability_matrix": 144,
    "ngram_counts": 27,
}
EMBED_KEY  = "contour_segment_embeddings"
EMBED_DIM  = 50


def pool_1d(arr: np.ndarray, factor: int = DOWNSAMPLE_FACTOR) -> np.ndarray:
    """Mean-pool (T,) -> (T//factor,)."""
    T = (len(arr) // factor) * factor
    return arr[:T].reshape(-1, factor).mean(axis=1).astype(np.float32)


def pool_2d(arr: np.ndarray, factor: int = DOWNSAMPLE_FACTOR) -> np.ndarray:
    """Mean-pool (T, D) -> (T//factor, D)."""
    T = (arr.shape[0] // factor) * factor
    return arr[:T].reshape(-1, factor, arr.shape[1]).mean(axis=1).astype(np.float32)


def clean(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)


def extract_track_id(stem: str) -> str:
    m = re.match(r"^(.+)_seg\d{3}$", stem)
    return m.group(1) if m else stem


# ── per-segment extraction ─────────────────────────────────────────────────

def build_static_tensor(data: dict) -> np.ndarray:
    """-> (1200, 13)"""
    channels = []
    for key in STATIC_SCALAR:
        channels.append(pool_1d(clean(data[key]))[:, None])  # (1200,1)
    for key, _ in STATIC_MULTI:
        channels.append(pool_2d(clean(data[key])))           # (1200, D)
    return np.concatenate(channels, axis=1)                  # (1200, 13)


def build_movement_tensor(data: dict) -> np.ndarray:
    """-> (1200, 17)"""
    channels = []
    for key in MOVEMENT_SCALAR:
        channels.append(pool_1d(clean(data[key]))[:, None])
    for key, _ in MOVEMENT_MULTI:
        channels.append(pool_2d(clean(data[key])))
    return np.concatenate(channels, axis=1)                  # (1200, 17)


def build_phrase_vector(data: dict) -> np.ndarray:
    """-> (321,)  [144 + 27 + 150]"""
    parts = []
    for key, expected in PHRASE_FLAT.items():
        arr = clean(np.array(data[key]).ravel())
        if arr.shape[0] != expected:
            arr = np.zeros(expected, dtype=np.float32)
        parts.append(arr)

    emb = np.array(data.get(EMBED_KEY, np.zeros((1, EMBED_DIM))), dtype=np.float32)
    if emb.ndim != 2 or emb.shape[1] != EMBED_DIM or emb.shape[0] == 0:
        emb = np.zeros((1, EMBED_DIM), dtype=np.float32)
    parts.append(emb.mean(axis=0))   # (50,)
    parts.append(emb.std(axis=0))    # (50,)
    parts.append(emb.max(axis=0))    # (50,)
    return clean(np.concatenate(parts))   # (321,)


# ── dataset assembly ───────────────────────────────────────────────────────

def load_metadata(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"track_id", "raga", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {missing}")
    df["track_id"] = df["track_id"].astype(str).str.strip()
    return df


def assemble_dataset(
    segment_dir: Path,
    meta_df: pd.DataFrame,
    mode: str,                  # static | movement | phrase | hybrid
) -> dict:
    meta_lookup = meta_df.set_index("track_id")[["raga", "split"]].to_dict("index")
    class_names = sorted(meta_df["raga"].unique().tolist())
    raga_to_idx = {r: i for i, r in enumerate(class_names)}

    X_temporal, X_phrase = [], []
    y_list, id_list, split_list = [], [], []
    track_id_list = []

    npz_files = sorted(segment_dir.glob("*.npz"))
    n_skip = 0

    for path in npz_files:
        track_id = extract_track_id(path.stem)
        if track_id not in meta_lookup:
            n_skip += 1
            log.debug(f"No metadata for {path.stem}")
            continue

        info   = meta_lookup[track_id]
        raga   = info["raga"]
        split  = info["split"]

        try:
            data = dict(np.load(path, allow_pickle=True))
        except Exception as e:
            log.warning(f"Cannot load {path.name}: {e}")
            n_skip += 1
            continue

        try:
            if mode == "static":
                temporal = build_static_tensor(data)      # (1200,13)
                phrase   = None
            elif mode == "movement":
                temporal = build_movement_tensor(data)    # (1200,17)
                phrase   = None
            elif mode == "phrase":
                temporal = None
                phrase   = build_phrase_vector(data)      # (321,)
            elif mode == "hybrid":
                static_t   = build_static_tensor(data)   # (1200,13)
                movement_t = build_movement_tensor(data)  # (1200,17)
                temporal   = np.concatenate([static_t, movement_t], axis=1)  # (1200,30)
                phrase     = build_phrase_vector(data)    # (321,)
        except Exception as e:
            log.warning(f"Feature build failed for {path.name}: {e}")
            n_skip += 1
            continue

        if temporal is not None:
            X_temporal.append(temporal)
        if phrase is not None:
            X_phrase.append(phrase)
        y_list.append(raga_to_idx[raga])
        id_list.append(path.stem)
        split_list.append(split)
        track_id_list.append(track_id)

    log.info(f"[{mode}] loaded={len(y_list)}  skipped={n_skip}")

    result = dict(
        y           = np.array(y_list, dtype=np.int32),
        ids         = np.array(id_list),
        track_ids   = np.array(track_id_list),
        splits      = np.array(split_list),
        class_names = np.array(class_names),
    )
    if X_temporal:
        result["X_temporal"] = np.stack(X_temporal, axis=0)
        log.info(f"  X_temporal shape: {result['X_temporal'].shape}")
    if X_phrase:
        result["X_phrase"] = np.stack(X_phrase, axis=0)
        log.info(f"  X_phrase   shape: {result['X_phrase'].shape}")

    return result


# ── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=Path, default=METADATA_CSV)
    parser.add_argument("--output_dir",   type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--feature_group",
        type=str,
        default=None,
        choices=["static", "movement", "phrase", "hybrid"],
    )

    parser.add_argument(
        "--segment_length",
        type=int,
        default=60,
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
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
    )
    args = parser.parse_args()
    overlap = args.overlap.lower() == "true"

    overlap_tag = "with_overlap" if overlap else "no_overlap"

    segment_dir = (
        BASE_SEGMENT_DIR /
        f"temporal_features_{args.segment_length}sec_{overlap_tag}"
    )

    log.info(f"Using segment directory: {segment_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_df = load_metadata(args.metadata_csv)
    if args.feature_group is not None:
        modes = [args.feature_group]
    else:
        modes = (
            args.modes
            if args.modes is not None
            else ["static", "movement", "phrase", "hybrid"]
        )
    log.info(f"Metadata: {len(meta_df)} tracks, {meta_df['raga'].nunique()} ragas")

    for mode in modes:
        log.info(f"=== Building [{mode}] dataset ===")
        dataset = assemble_dataset(segment_dir, meta_df, mode)
        out_path = (
            args.output_dir /
            f"temporal_{mode}_{args.segment_length}sec_{overlap_tag}.npz"
        )
        np.savez_compressed(out_path, **dataset)
        log.info(f"Saved {out_path}")


if __name__ == "__main__":
    main()
