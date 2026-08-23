# src/main_model/kfold_splits.py
#
# Generates track-level STRATIFIED k-fold split assignments.
#
# Design rationale (see chat for full discussion):
#   - Splitting happens at the TRACK level, using the metadata CSV, before
#     any segmentation/tensor-building touches the data. This guarantees
#     every fold stays track-disjoint (no segment-leakage risk, per your
#     project's section 9 leakage requirements) regardless of how many
#     segments each track produces.
#   - For each of the k folds, the held-out portion becomes that fold's
#     TEST set. The remaining (k-1)/k of tracks are further split into
#     train/val via a stratified shuffle split, because the pipeline's
#     checkpoint selection (val_loss) and LR scheduler both require a
#     validation set within every fold -- k-fold does not remove the need
#     for train/val/test, it just changes what "test" means per fold.
#   - Stratification is by raga label at every step (both the outer k-fold
#     and the inner train/val split), so class balance is preserved as much
#     as possible given small per-class counts.
#   - Output is a single JSON file mapping fold_id -> {track_id: split}.
#     This does NOT touch or require rebuilding the tensor .npz files --
#     temporal_dataset.py can remap the already-built tensors' stored
#     track_ids onto whichever fold's split assignment you pass in.

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def verify_fold_coverage(fold_assignments: dict, ragas: np.ndarray, track_ids: np.ndarray) -> None:
    """
    Explicit post-hoc verification that every raga appears in train, val,
    AND test for every fold -- the actual result, not an estimate.

    This replaces a previous pre-split heuristic check that used
    max(1, round(...)) and could therefore never fire (a real bug: the
    max(1, ...) floor made the "< 1" warning condition unreachable). This
    function checks the ACTUAL assignment dict, the same way you'd check
    it with a pandas groupby crosstab, and raises (not just warns) if any
    raga is completely absent from a split in any fold.
    """
    track_to_raga = dict(zip(track_ids, ragas))
    all_ragas = sorted(set(ragas))

    problems = []
    for fold_id, assignment in fold_assignments.items():
        counts = {r: {"train": 0, "val": 0, "test": 0} for r in all_ragas}
        for track_id, split in assignment.items():
            raga = track_to_raga[track_id]
            counts[raga][split] += 1

        log.info(f"--- Fold {fold_id} raga x split coverage ---")
        for raga in all_ragas:
            c = counts[raga]
            flag = ""
            if c["train"] == 0 or c["val"] == 0 or c["test"] == 0:
                flag = "  <-- MISSING FROM A SPLIT"
                problems.append((fold_id, raga, c))
            log.info(f"  {raga:20s} train={c['train']:2d} val={c['val']:2d} test={c['test']:2d}{flag}")

    if problems:
        detail = "; ".join(
            f"fold {fid} raga '{r}' counts={c}" for fid, r, c in problems
        )
        raise ValueError(
            f"Fold coverage check FAILED -- {len(problems)} (fold, raga) "
            f"combination(s) have zero examples in train, val, or test: {detail}. "
            f"Fold splits were NOT saved. Reduce k, increase val_fraction "
            f"tolerance, or address class imbalance."
        )

    log.info("Coverage check passed: every raga present in train/val/test for every fold.")


def generate_kfold_splits(
    metadata_csv: Path,
    k: int = 5,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict:
    """
    Returns:
        {
          "0": {"<track_id>": "train"|"val"|"test", ...},
          "1": {...},
          ...
          "k-1": {...}
        }
    """
    df = pd.read_csv(metadata_csv)
    missing = {"track_id", "raga"} - set(df.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {missing}")

    df = df.reset_index(drop=True)
    track_ids = df["track_id"].astype(str).values
    ragas = df["raga"].astype(str).values

    class_counts = Counter(ragas)
    min_class_count = min(class_counts.values())
    if min_class_count < k:
        raise ValueError(
            f"Cannot do {k}-fold stratified CV: smallest class "
            f"('{min(class_counts, key=class_counts.get)}') has only "
            f"{min_class_count} tracks, which is fewer than k={k}. "
            f"Reduce k or address class imbalance first."
        )

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    fold_assignments = {}

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(track_ids, ragas)):
        test_tracks = track_ids[test_idx]

        trainval_tracks = track_ids[trainval_idx]
        trainval_ragas = ragas[trainval_idx]

        # NOTE: the old pre-split heuristic check that used to live here
        # (max(1, round(min_trainval * val_fraction)) < 1) was DEAD CODE --
        # the max(1, ...) floor made that condition unreachable, so it could
        # never actually warn about anything. Removed. Real verification now
        # happens post-hoc via verify_fold_coverage() below, after all folds
        # are built, checking the ACTUAL resulting counts rather than an
        # estimate computed before the split even happened.

        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=seed + fold_idx
        )
        train_sub_idx, val_sub_idx = next(sss.split(trainval_tracks, trainval_ragas))

        train_tracks = trainval_tracks[train_sub_idx]
        val_tracks = trainval_tracks[val_sub_idx]

        assignment = {}
        for t in train_tracks:
            assignment[t] = "train"
        for t in val_tracks:
            assignment[t] = "val"
        for t in test_tracks:
            assignment[t] = "test"

        fold_assignments[str(fold_idx)] = assignment

        log.info(
            f"Fold {fold_idx}: train={len(train_tracks)}  "
            f"val={len(val_tracks)}  test={len(test_tracks)}"
        )

    # Explicit, real, post-hoc coverage check -- same principle as your own
    # groupby/unstack crosstab check for the non-fold split, adapted to
    # verify every fold rather than a single split. Raises if any raga is
    # missing from any split in any fold; fold_assignments is NOT returned
    # (and therefore not saved to disk) if this fails.
    verify_fold_coverage(fold_assignments, ragas, track_ids)

    return fold_assignments


def main():
    parser = argparse.ArgumentParser(description="Generate track-level stratified k-fold splits")
    parser.add_argument("--metadata_csv", type=Path, required=True)
    parser.add_argument("--output_path", type=Path,
                        default=Path("data/metadata/kfold_splits.json"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fold_assignments = generate_kfold_splits(
        metadata_csv=args.metadata_csv,
        k=args.k,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump({
            "k": args.k,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "metadata_csv": str(args.metadata_csv),
            "folds": fold_assignments,
        }, f, indent=2)

    log.info(f"Saved k-fold split assignments to {args.output_path}")


if __name__ == "__main__":
    main()