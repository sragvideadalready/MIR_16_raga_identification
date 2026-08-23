# src/main_model/temporal_dataset.py
#
# AUDIT NOTE: One addition vs. the uploaded file: TemporalDataset now also
# carries per-segment `ids` (the original npz stem, e.g. "trackX_seg003"),
# alongside the existing `track_ids`. The uploaded version only exposed
# track_ids, which meant predictions could not be traced back to the exact
# segment file. This is an additive change (new optional field) and does not
# alter split logic, scaling, or any existing behavior -- flagging per
# section 22 rather than changing silently.
#
# Everything else (train-only scaler fitting, track-disjoint split masks,
# class-weight computation) is unchanged from the uploaded file.

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TemporalDataset(Dataset):
    """
    Dataset for temporal tensor + optional phrase vector inputs.

    X_temporal : (N, T, C)  -> model receives (N, C, T) after transpose
    X_phrase   : (N, D)     optional
    y          : (N,)
    """

    def __init__(
        self,
        X_temporal: Optional[np.ndarray],
        y: np.ndarray,
        X_phrase: Optional[np.ndarray] = None,
        track_ids: Optional[np.ndarray] = None,
        ids: Optional[np.ndarray] = None,
    ):
        self.X_temporal = torch.tensor(X_temporal, dtype=torch.float32) \
            if X_temporal is not None else None
        self.X_phrase = torch.tensor(X_phrase, dtype=torch.float32) \
            if X_phrase is not None else None
        self.y = torch.tensor(y, dtype=torch.long)
        self.track_ids = np.array(track_ids) if track_ids is not None else None
        self.ids = np.array(ids) if ids is not None else None

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        item = {"y": self.y[idx]}
        if self.track_ids is not None:
            item["track_id"] = self.track_ids[idx]
        if self.ids is not None:
            item["id"] = self.ids[idx]
        if self.X_temporal is not None:
            # transpose (T, C) -> (C, T) for Conv1d
            item["temporal"] = self.X_temporal[idx].T
        if self.X_phrase is not None:
            item["phrase"] = self.X_phrase[idx]
        return item


def _split_mask(splits: np.ndarray, split_name: str) -> np.ndarray:
    return splits == split_name


def load_dataset_npz(npz_path: Path) -> dict:
    data = dict(np.load(npz_path, allow_pickle=True))
    return data


def make_split_datasets(
    npz_path: Path,
    scaler_temporal=None,
    scaler_phrase=None,
    fit_scaler: bool = False,
    split_override: Optional[dict] = None,
) -> Tuple[TemporalDataset, TemporalDataset, TemporalDataset]:
    """
    Load npz and split into train/val/test TemporalDatasets.
    Optionally fit and apply scalers (fit only on train).
    Returns (train_ds, val_ds, test_ds).

    split_override: optional {track_id: "train"|"val"|"test"} mapping (e.g.
        from kfold_splits.py). When provided, this REPLACES the npz file's
        baked-in "splits" array on a per-segment basis (every segment
        inherits its track's split from this mapping instead), so the same
        already-built tensor .npz can be reused across k-fold runs without
        rebuilding tensors per fold. Every track_id present in the npz MUST
        appear in split_override, or this raises -- silently falling back
        to the baked-in split for missing tracks would risk mixing two
        different splitting schemes in one run.
    """
    data      = load_dataset_npz(npz_path)
    y         = data["y"].astype(np.int32)
    track_ids = data["track_ids"]
    ids       = data["ids"] if "ids" in data else None

    if split_override is not None:
        missing = set(str(t) for t in track_ids) - set(split_override.keys())
        if missing:
            raise ValueError(
                f"split_override is missing {len(missing)} track_id(s) present "
                f"in the tensor file, e.g. {list(missing)[:5]}. Every track "
                f"in the npz must have an explicit split assignment -- "
                f"refusing to silently fall back to the baked-in split."
            )
        splits = np.array([split_override[str(t)] for t in track_ids])
    else:
        splits = data["splits"]

    has_temporal = "X_temporal" in data
    has_phrase   = "X_phrase"   in data

    X_t = data["X_temporal"] if has_temporal else None   # (N, T, C)
    X_p = data["X_phrase"]   if has_phrase   else None   # (N, D)

    datasets = []
    for split_name in ("train", "val", "test"):
        mask = _split_mask(splits, split_name)

        xt_split = X_t[mask] if X_t is not None else None
        xp_split = X_p[mask] if X_p is not None else None
        y_split  = y[mask]
        track_ids_split = track_ids[mask]
        ids_split = ids[mask] if ids is not None else None

        # scaler: fit on train, transform all
        if xt_split is not None and scaler_temporal is not None:
            N, T, C = xt_split.shape
            flat = xt_split.reshape(-1, C)
            if fit_scaler and split_name == "train":
                scaler_temporal.fit(flat)
            xt_split = scaler_temporal.transform(flat).reshape(N, T, C).astype(np.float32)

        if xp_split is not None and scaler_phrase is not None:
            if fit_scaler and split_name == "train":
                scaler_phrase.fit(xp_split)
            xp_split = scaler_phrase.transform(xp_split).astype(np.float32)

        datasets.append(
            TemporalDataset(
                xt_split,
                y_split,
                xp_split,
                track_ids=track_ids_split,
                ids=ids_split,
            )
        )

    return tuple(datasets)


def make_dataloaders(
    train_ds: TemporalDataset,
    val_ds: TemporalDataset,
    test_ds: TemporalDataset,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    # AUDIT NOTE (flagged, not changed): drop_last=True on the train loader
    # means the final partial batch is dropped every epoch. This was already
    # the case in the uploaded file. With the smaller 16-raga dataset this
    # may discard a larger *proportion* of an epoch than before. Not changed
    # without your confirmation -- this is existing baseline-model behavior,
    # not something introduced by this audit.
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    return train_dl, val_dl, test_dl


def compute_class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights for CrossEntropyLoss."""
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)
